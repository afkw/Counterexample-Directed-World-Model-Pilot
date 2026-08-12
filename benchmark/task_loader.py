"""Load and validate benchmark task instances.

Two task shapes are accepted.

*Legacy* (the nine shipped tasks) declares `rule` as four fixed properties::

    "rule": {"minimum_amount": 50, "requires_verified": true,
             "requires_not_frozen": true, "premium_bypass": false}

*Carve-out* declares its own input fields, a base rule, and named exceptions::

    "fields": [...], "base_rule": {...}, "carveouts": [{...}]

Both are compiled to a single ground-truth rulebook, so one scorer covers
both. A legacy task additionally keeps its `TransactionRule` so the original
component-level evaluator and the Gemini agent keep working untouched.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field as dataclass_field
from pathlib import Path
from typing import Any, Literal

from benchmark.fields import FieldSchema, parse_field
from benchmark.legacy import legacy_base_rule, legacy_carveouts, legacy_field_specs
from benchmark.rulebook import RulebookError, validate_rulebook
from environment import TransactionRule

TASK_DIRECTORY = Path(__file__).parent / "tasks"
Difficulty = Literal["easy", "medium", "hard"]
HypothesisForm = Literal["fields", "rulebook"]
Polarity = Literal["blocking", "permitting"]


@dataclass(frozen=True)
class CarveOut:
    """A named exception to the base rule, with the metadata the headline
    metric needs: does it block a payment the base rule accepts, or permit one
    it rejects?"""

    name: str
    polarity: Polarity
    prior: str
    rules: list[dict[str, Any]]


@dataclass(frozen=True)
class TaskInstance:
    task_id: str
    family: str
    instruction: str
    max_experiments: int
    difficulty: Difficulty
    schema: FieldSchema
    base_rule: dict[str, Any]
    carveouts: tuple[CarveOut, ...] = ()
    hypothesis_form: HypothesisForm = "fields"
    rule: TransactionRule | None = None
    hint: str = ""
    notes: str = ""

    def ground_truth_rulebook(self) -> dict[str, Any]:
        """Carve-outs are checked first, in declaration order, then the base."""
        rules: list[dict[str, Any]] = []
        for carveout in self.carveouts:
            rules.extend(carveout.rules)
        rules.extend(self.base_rule["rules"])
        return {"rules": rules, "default": self.base_rule.get("default", "fail")}

    def is_legacy(self) -> bool:
        return self.rule is not None

    def public_info(self) -> dict[str, Any]:
        """Agent-visible metadata; deliberately excludes ground truth.

        Note what is *not* here: the number of carve-outs, their names, their
        polarity, and which fields are relevant. `hint` is opt-in per task and
        never names a specific exception.
        """
        return {
            "task_id": self.task_id,
            "family": self.family,
            "instruction": self.instruction,
            "max_experiments": self.max_experiments,
            "difficulty": self.difficulty,
            "fields": self.schema.public(),
            "hypothesis_form": self.hypothesis_form,
        }


def _parse_carveout(data: dict[str, Any], source: str, index: int) -> CarveOut:
    name = str(data.get("name", f"carveout_{index}"))
    polarity = data.get("polarity")
    if polarity not in {"blocking", "permitting"}:
        raise ValueError(f"{source}: carve-out {name!r} needs polarity blocking|permitting")
    rules = data.get("rules")
    if rules is None and "if" in data:  # single-rule shorthand
        rules = [{"if": data["if"], "then": data.get("then", "fail")}]
    if not isinstance(rules, list) or not rules:
        raise ValueError(f"{source}: carve-out {name!r} has no rules")
    return CarveOut(
        name=name,
        polarity=polarity,
        prior=str(data.get("prior", "neutral")),
        rules=rules,
    )


def _parse_task(data: dict[str, Any], source: Path) -> TaskInstance:
    name = source.name
    required = {"task_id", "family", "instruction", "max_experiments", "difficulty"}
    missing = required - data.keys()
    if missing:
        raise ValueError(f"{name}: missing fields {sorted(missing)}")
    if data["difficulty"] not in {"easy", "medium", "hard"}:
        raise ValueError(f"{name}: invalid difficulty")
    if not isinstance(data["max_experiments"], int) or data["max_experiments"] < 1:
        raise ValueError(f"{name}: max_experiments must be positive")

    legacy_rule: TransactionRule | None = None
    if "rule" in data:
        if "base_rule" in data:
            raise ValueError(f"{name}: use either 'rule' (legacy) or 'base_rule', not both")
        try:
            legacy_rule = TransactionRule(**data["rule"])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name}: invalid rule: {exc}") from exc
        if not 0 <= legacy_rule.minimum_amount <= 500:
            raise ValueError(f"{name}: minimum_amount must be between 0 and 500")
        field_data = data.get("fields") or legacy_field_specs(legacy_rule)
        base_rule = legacy_base_rule(legacy_rule)
        carveout_data = legacy_carveouts(legacy_rule)
        default_form: HypothesisForm = "fields"
    else:
        if "base_rule" not in data or "fields" not in data:
            raise ValueError(f"{name}: needs either 'rule', or both 'fields' and 'base_rule'")
        field_data = data["fields"]
        base_rule = data["base_rule"]
        carveout_data = data.get("carveouts", [])
        default_form = "rulebook"

    try:
        schema = FieldSchema([parse_field(f) for f in field_data])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{name}: invalid fields: {exc}") from exc

    carveouts = tuple(
        _parse_carveout(c, name, i) for i, c in enumerate(carveout_data)
    )

    hypothesis_form = data.get("hypothesis_form", default_form)
    if hypothesis_form not in {"fields", "rulebook"}:
        raise ValueError(f"{name}: hypothesis_form must be 'fields' or 'rulebook'")
    if hypothesis_form == "fields" and legacy_rule is None:
        raise ValueError(f"{name}: the 'fields' hypothesis form requires a legacy 'rule'")

    task = TaskInstance(
        task_id=str(data["task_id"]),
        family=str(data["family"]),
        instruction=str(data["instruction"]),
        max_experiments=data["max_experiments"],
        difficulty=data["difficulty"],
        schema=schema,
        base_rule=base_rule,
        carveouts=carveouts,
        hypothesis_form=hypothesis_form,
        rule=legacy_rule,
        hint=str(data.get("hint", "")),
        notes=str(data.get("notes", "")),
    )

    try:
        validate_rulebook(task.ground_truth_rulebook(), schema)
    except RulebookError as exc:
        raise ValueError(f"{name}: ground truth does not compile: {exc}") from exc
    if schema.grid_size() > 2_000_000:
        raise ValueError(f"{name}: scoring grid of {schema.grid_size()} states is too large")
    return task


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


def list_tasks(
    difficulty: Difficulty | None = None,
    task_directory: Path = TASK_DIRECTORY,
    family: str | None = None,
) -> list[str]:
    ids = sorted(path.stem for path in task_directory.glob("*.json"))
    selected = []
    for task_id in ids:
        task = load_task(task_id, task_directory)
        if difficulty is not None and task.difficulty != difficulty:
            continue
        if family is not None and task.family != family:
            continue
        selected.append(task_id)
    return selected
