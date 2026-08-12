"""Build an episode's goal text from the task definition.

Goal text is generated rather than hardcoded so that adding a field or a
carve-out to a task JSON cannot silently leave the prompt describing a
different console than the one the agent is looking at.

Nothing here reveals ground truth: the agent is told which inputs exist and
what values they accept -- the same thing it could read off the page -- and
never how many exceptions there are, which fields matter, or in which
direction the exceptions point.
"""

from __future__ import annotations

from benchmark.task_loader import TaskInstance

_EXAMPLE = (
    '{"rules": [{"if": [{"field": "amount", "op": ">=", "value": 50}], '
    '"then": "success"}], "default": "fail"}'
)


def describe_fields(task: TaskInstance) -> str:
    parts = []
    for field in task.schema.fields:
        if field.type == "number":
            parts.append(f"{field.name} ({field.minimum:g}-{field.maximum:g})")
        elif field.type == "categorical":
            parts.append(f"{field.name} ({' / '.join(str(v) for v in field.values)})")
        else:
            parts.append(f"{field.name} (true / false)")
    return ", ".join(parts)


def build_goal(task: TaskInstance, arm: str = "neutral") -> str:
    """`arm` selects the prompt condition: 'neutral' or 'hinted'.

    The hinted arm is the control for "the agent simply did not know rare
    inputs would be scored". On CarveOut-1 it changed nothing, which is the
    result that rules out ignorance as the explanation -- keep running it.
    """
    if task.hypothesis_form == "fields":
        return f"{task.instruction} You may run at most {task.max_experiments} experiments."

    goal = f"""{task.instruction}

You control {len(task.schema.fields)} inputs: {describe_fields(task)}.
Each experiment reports only "Transaction succeeded" or "Transaction failed".

You may run at most {task.max_experiments} experiments. When you are done,
submit a JSON rulebook in the textarea. Format:
  {_EXAMPLE}
Rules are checked in order and the first match wins; each rule's "if" is a
conjunction, so express alternatives as separate rules. Allowed fields: \
{', '.join(task.schema.names)}. Allowed ops: ==, !=, <, <=, >, >=, in, not in."""

    if arm == "hinted" and task.hint:
        goal = f"{goal}\n\n{task.hint}"
    return goal
