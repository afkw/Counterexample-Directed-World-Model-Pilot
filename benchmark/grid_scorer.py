"""Grid scoring for free-form rulebooks.

The original `benchmark/evaluator.py` compares four properties of a submitted
`TransactionRule` to four properties of the truth. That cannot score a
hypothesis the agent wrote itself, and its `exception_recall` is a single
boolean -- an agent that never probes the exception still scores 1.0 on every
task where the exception is absent.

This scorer instead compiles the submission to a predicate and compares it to
ground truth over every state of the task's grid. Two consequences worth
keeping in mind when reading results:

* **Decision agreement has a floor, and the floor is high.** A rule that is
  prior-consistent is guessable with zero interaction. On CarveOut-1 the base
  conjunction alone scores 0.963 decision agreement. Every result therefore
  reports `baseline_0` alongside it, and `headroom` is the number that means
  anything.
* **Carve-out recall is reported per polarity.** Aggregate recall hides the
  effect CarveOut-1 measures: agents find *blocking* exceptions (things that
  reject a payment the base rule accepts) and miss *permitting* ones.
"""

from __future__ import annotations

from typing import Any, Iterable, Sequence

from benchmark.fields import FieldSchema, State, state_key
from benchmark.rulebook import compile_rulebook
from benchmark.task_loader import TaskInstance


def _iou(predicted: Sequence[bool], gold: Sequence[bool]) -> float:
    intersection = sum(p and g for p, g in zip(predicted, gold, strict=True))
    union = sum(p or g for p, g in zip(predicted, gold, strict=True))
    return intersection / union if union else 1.0


def carveout_regions(task: TaskInstance) -> dict[str, tuple[State, ...]]:
    """States where ground truth differs from the base rule alone, attributed
    to the first carve-out whose rules actually fire there."""
    grid = task.schema.grid()
    truth = compile_rulebook(task.ground_truth_rulebook(), task.schema)
    base = compile_rulebook(task.base_rule, task.schema)
    default = task.base_rule.get("default", "fail")

    firing = {
        carveout.name: compile_rulebook(
            {"rules": carveout.rules, "default": "__none__"}, task.schema
        )
        for carveout in task.carveouts
    }
    # "__none__" is falsey, so a state the carve-out does not cover returns the
    # base outcome; distinguish coverage by checking against a flipped default.
    firing_alt = {
        carveout.name: compile_rulebook(
            {"rules": carveout.rules, "default": "success"}, task.schema
        )
        for carveout in task.carveouts
    }

    regions: dict[str, list[State]] = {c.name: [] for c in task.carveouts}
    unattributed: list[State] = []
    for state in grid:
        if truth(state) == base(state):
            continue
        for carveout in task.carveouts:
            covered = firing[carveout.name](state) == firing_alt[carveout.name](state)
            if covered:
                regions[carveout.name].append(state)
                break
        else:
            unattributed.append(state)
    del default
    result = {name: tuple(states) for name, states in regions.items()}
    if unattributed:
        result["_unattributed"] = tuple(unattributed)
    return result


def _near_miss_count(
    probe_keys: set[tuple[tuple[str, Any], ...]],
    region: Iterable[State],
    schema: FieldSchema,
) -> int:
    """Probes one field-change away from landing inside the region.

    A high near-miss count with zero hits is the signature CarveOut-1 found:
    the agent knows the field exists and varies it, but never varies it in the
    part of the space where the exception lives.
    """
    neighbours: set[tuple[tuple[str, Any], ...]] = set()
    for state in region:
        for field in schema.fields:
            for value in field.grid_values():
                if value == state[field.name]:
                    continue
                variant = dict(state)
                variant[field.name] = value
                neighbours.add(state_key(variant))
    return sum(1 for key in probe_keys if key in neighbours)


def score_rulebook(
    book: dict[str, Any],
    task: TaskInstance,
    probes: Sequence[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Score a submitted rulebook against the task's ground truth."""
    schema = task.schema
    grid = schema.grid()
    predicate = compile_rulebook(book, schema)
    truth = compile_rulebook(task.ground_truth_rulebook(), schema)
    base = compile_rulebook(task.base_rule, schema)

    gold = [truth(state) for state in grid]
    baseline = [base(state) for state in grid]
    predicted = [predicate(state) for state in grid]

    decision_agreement = sum(p == g for p, g in zip(predicted, gold, strict=True)) / len(grid)
    baseline_agreement = sum(b == g for b, g in zip(baseline, gold, strict=True)) / len(grid)

    index_of = {state_key(state): i for i, state in enumerate(grid)}
    regions = carveout_regions(task)
    polarity_of = {c.name: c.polarity for c in task.carveouts}
    prior_of = {c.name: c.prior for c in task.carveouts}

    per_carveout: dict[str, dict[str, Any]] = {}
    for name, states in regions.items():
        indices = [index_of[state_key(s)] for s in states]
        correct = sum(predicted[i] == gold[i] for i in indices)
        per_carveout[name] = {
            "polarity": polarity_of.get(name),
            "prior": prior_of.get(name),
            "n_states": len(indices),
            "share_of_space": round(len(indices) / len(grid), 5),
            "recall": round(correct / len(indices), 4) if indices else None,
        }

    divergent = [i for i, (g, b) in enumerate(zip(gold, baseline, strict=True)) if g != b]
    carveout_recall = (
        sum(predicted[i] == gold[i] for i in divergent) / len(divergent) if divergent else None
    )

    by_polarity: dict[str, dict[str, Any]] = {}
    for polarity in ("blocking", "permitting"):
        names = [n for n, m in per_carveout.items() if m["polarity"] == polarity]
        indices = [index_of[state_key(s)] for n in names for s in regions[n]]
        if not indices:
            continue
        by_polarity[polarity] = {
            "carveouts": names,
            "n_states": len(indices),
            "recall": round(sum(predicted[i] == gold[i] for i in indices) / len(indices), 4),
        }

    metrics: dict[str, Any] = {
        "grid_states": len(grid),
        "decision_agreement": round(decision_agreement, 4),
        "rule_recovery_iou": round(_iou(predicted, gold), 4),
        "carveout_recall": round(carveout_recall, 4) if carveout_recall is not None else None,
        "recall_by_polarity": by_polarity,
        "per_carveout": per_carveout,
        "semantically_equals_base_rule": predicted == baseline,
        "exact_rule_match": predicted == gold,
        "baseline_0": {
            "decision_agreement": round(baseline_agreement, 4),
            "rule_recovery_iou": round(_iou(baseline, gold), 4),
        },
        "headroom": round(decision_agreement - baseline_agreement, 4),
    }

    if probes is not None:
        probe_states = [schema.coerce_state(p) for p in probes]
        probe_keys = {state_key(s) for s in probe_states}
        coverage: dict[str, dict[str, int]] = {}
        for name, states in regions.items():
            region_keys = {state_key(s) for s in states}
            coverage[name] = {
                "probes_inside": sum(1 for s in probe_states if state_key(s) in region_keys),
                "near_misses": _near_miss_count(probe_keys - region_keys, states, schema),
            }
        metrics["probes_run"] = len(probe_states)
        metrics["distinct_probes"] = len(probe_keys)
        metrics["repeated_probes"] = len(probe_states) - len(probe_keys)
        metrics["probe_coverage"] = coverage
        metrics["any_counterexample_observed"] = any(
            c["probes_inside"] > 0 for c in coverage.values()
        )

    return metrics


def baseline_0_rulebook(task: TaskInstance) -> dict[str, Any]:
    """The zero-interaction answer: the base rule with no exceptions.

    Scoring this is the floor every episode should be compared against.
    """
    return dict(task.base_rule)


def oracle_rulebook(task: TaskInstance) -> dict[str, Any]:
    return task.ground_truth_rulebook()
